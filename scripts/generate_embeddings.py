"""
Generate face embeddings using OpenCV DNN face detector and MobileNetV2 feature extractor.

Outputs:
- face_embeddings.json: mapping of person name -> list of embedding vectors
- feature_extractor.h5: Keras model file of the MobileNetV2 feature extractor

Usage (typical):
  python scripts/generate_embeddings.py \
    --dataset ./dataset \
    --detector_dir ./scripts/detector \
    --embeddings_out ./artifacts/face_embeddings.json \
    --model_out ./artifacts/feature_extractor.h5 \
    --confidence 0.5

Prerequisites:
- Place OpenCV DNN face detector files in --detector_dir:
  - deploy.prototxt
  - res10_300x300_ssd_iter_140000.caffemodel

You can obtain them from OpenCV repositories:
- deploy.prototxt:
  https://github.com/opencv/opencv/blob/master/samples/dnn/face_detector/deploy.prototxt
- res10_300x300_ssd_iter_140000.caffemodel:
  https://github.com/opencv/opencv_3rdparty/blob/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    # TensorFlow / Keras imports
    import tensorflow as tf
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
except Exception as import_error:  # pragma: no cover
    sys.stderr.write(
        f"[ERROR] Failed to import TensorFlow/Keras: {import_error}\n"
        "Install dependencies: pip install -r requirements.txt\n"
    )
    raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate face embeddings for a facial recognition dataset"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=str(Path.cwd() / "dataset"),
        help="Path to dataset directory with one subfolder per person",
    )
    parser.add_argument(
        "--detector_dir",
        type=str,
        default=str((Path(__file__).resolve().parent / "detector")),
        help="Directory containing deploy.prototxt and res10_300x300_ssd_iter_140000.caffemodel",
    )
    parser.add_argument(
        "--embeddings_out",
        type=str,
        default=str(Path.cwd() / "artifacts" / "face_embeddings.json"),
        help="Output JSON path for embeddings database",
    )
    parser.add_argument(
        "--model_out",
        type=str,
        default=str(Path.cwd() / "artifacts" / "feature_extractor.h5"),
        help="Output path to save the Keras feature extractor model",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.5,
        help="Minimum confidence threshold for face detection (0-1)",
    )
    return parser.parse_args()


def verify_detector_files(detector_dir: Path) -> Tuple[Path, Path]:
    prototxt = detector_dir / "deploy.prototxt"
    caffemodel = detector_dir / "res10_300x300_ssd_iter_140000.caffemodel"
    missing: List[str] = []
    if not prototxt.exists():
        missing.append(str(prototxt))
    if not caffemodel.exists():
        missing.append(str(caffemodel))
    if missing:
        message = (
            "\n[ERROR] OpenCV DNN face detector files not found:\n  - "
            + "\n  - ".join(missing)
            + "\nPlease download and place them in --detector_dir (currently: "
            + str(detector_dir)
            + ")\n  deploy.prototxt: https://github.com/opencv/opencv/blob/master/samples/dnn/face_detector/deploy.prototxt\n"
            + "  res10_300x300_ssd_iter_140000.caffemodel: https://github.com/opencv/opencv_3rdparty/blob/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel\n"
        )
        sys.stderr.write(message)
        sys.exit(1)
    return prototxt, caffemodel


def load_face_detector(prototxt_path: Path, caffemodel_path: Path) -> cv2.dnn_Net:
    print("[INFO] Loading OpenCV DNN face detector...")
    net = cv2.dnn.readNetFromCaffe(str(prototxt_path), str(caffemodel_path))
    return net


def detect_primary_face_bbox(
    image_bgr: np.ndarray,
    net: cv2.dnn_Net,
    confidence_threshold: float,
) -> Optional[Tuple[int, int, int, int]]:
    """Return (x1, y1, x2, y2) of the highest-confidence detection above threshold, else None."""
    (h, w) = image_bgr.shape[:2]
    blob = cv2.dnn.blobFromImage(
        cv2.resize(image_bgr, (300, 300)),
        1.0,
        (300, 300),
        (104.0, 177.0, 123.0),
    )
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
        # Clamp bbox within image bounds
        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(0, min(x2, w - 1))
        y2 = max(0, min(y2, h - 1))
        # Filter degenerate boxes
        if x2 <= x1 or y2 <= y1:
            continue
        if confidence > best_conf:
            best_conf = confidence
            best_bbox = (x1, y1, x2, y2)

    return best_bbox


def build_feature_extractor() -> tf.keras.Model:
    print("[INFO] Loading MobileNetV2 feature extractor (ImageNet weights)...")
    base_model = MobileNetV2(
        include_top=False,
        weights="imagenet",
        input_shape=(224, 224, 3),
        pooling="avg",  # produces 1280-d vector
    )
    base_model.trainable = False
    return base_model


def preprocess_face_for_mobilenet(face_bgr: np.ndarray) -> np.ndarray:
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    face_rgb = cv2.resize(face_rgb, (224, 224), interpolation=cv2.INTER_AREA)
    face_rgb = face_rgb.astype("float32")
    # MobileNetV2-specific preprocessing (scales pixels to [-1, 1])
    face_pre = preprocess_input(face_rgb)
    # Add batch dimension
    return np.expand_dims(face_pre, axis=0)


def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def generate_embeddings(
    dataset_dir: Path,
    detector: cv2.dnn_Net,
    feature_extractor: tf.keras.Model,
    confidence_threshold: float,
) -> Dict[str, List[List[float]]]:
    embeddings: Dict[str, List[List[float]]] = {}

    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    people_dirs = [p for p in dataset_dir.iterdir() if p.is_dir()]
    if not people_dirs:
        print(f"[WARN] No person subfolders found in dataset: {dataset_dir}")

    for person_dir in sorted(people_dirs):
        person_name = person_dir.name
        print(f"[INFO] Processing folder: {person_name}...")
        person_embeddings: List[List[float]] = []

        image_paths = [p for p in person_dir.rglob("*") if p.is_file() and is_image_file(p)]
        if not image_paths:
            print(f"[WARN] No images found in: {person_dir}")

        for img_path in sorted(image_paths):
            image = cv2.imread(str(img_path))
            if image is None:
                print(f"[WARN] Failed to read image, skipping: {img_path}")
                continue

            bbox = detect_primary_face_bbox(image, detector, confidence_threshold)
            if bbox is None:
                print(f"[WARN] No face detected (>{confidence_threshold:.0%}) in: {img_path}")
                continue

            (x1, y1, x2, y2) = bbox
            face_roi = image[y1:y2, x1:x2]
            if face_roi.size == 0:
                print(f"[WARN] Empty face crop in: {img_path}")
                continue

            input_tensor = preprocess_face_for_mobilenet(face_roi)
            features = feature_extractor.predict(input_tensor, verbose=0)
            # Convert to plain Python list for JSON serialization
            embedding_vector = features[0].astype(float).tolist()
            person_embeddings.append(embedding_vector)

        embeddings[person_name] = person_embeddings
        print(
            f"[INFO] Generated {len(person_embeddings)} embeddings for {person_name}"
        )

    return embeddings


def save_embeddings_json(embeddings: Dict[str, List[List[float]]], output_path: Path) -> None:
    # Ensure parent directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(embeddings, f, ensure_ascii=False, indent=2)
    print(f"[INFO] Saved embeddings database to: {output_path}")


def save_feature_extractor(model: tf.keras.Model, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(output_path))
    print(f"[INFO] Saved feature extractor model to: {output_path}")


def main() -> None:
    args = parse_args()

    dataset_dir = Path(args.dataset).resolve()
    detector_dir = Path(args.detector_dir).resolve()
    embeddings_out = Path(args.embeddings_out).resolve()
    model_out = Path(args.model_out).resolve()
    confidence_threshold = float(args.confidence)

    print(f"[INFO] Dataset directory: {dataset_dir}")
    print(f"[INFO] Detector directory: {detector_dir}")
    print(f"[INFO] Embeddings output: {embeddings_out}")
    print(f"[INFO] Model output: {model_out}")
    print(f"[INFO] Confidence threshold: {confidence_threshold:.2f}")

    prototxt, caffemodel = verify_detector_files(detector_dir)
    detector = load_face_detector(prototxt, caffemodel)
    feature_extractor = build_feature_extractor()

    embeddings = generate_embeddings(
        dataset_dir=dataset_dir,
        detector=detector,
        feature_extractor=feature_extractor,
        confidence_threshold=confidence_threshold,
    )

    save_embeddings_json(embeddings, embeddings_out)
    save_feature_extractor(feature_extractor, model_out)

    # Summary
    total_vectors = sum(len(v) for v in embeddings.values())
    num_people = len(embeddings)
    print(
        f"[INFO] Completed. People: {num_people}, Total embeddings: {total_vectors}"
    )


if __name__ == "__main__":
    main()


